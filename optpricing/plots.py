"""Figures for the README and the study guide."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .models import atm_vol, fit_smile, smile_features
from .pricing import binomial_price, bs_price

COLOR = {"flat": "#9AA3AE", "persist": "#C98A2B", "ridge": "#4C8C6B", "carry": "#7A5BA6", "boost": "#1F5FBF"}
LABEL = {"flat": "Flat Black-Scholes", "persist": "Yesterday's volatility", "ridge": "Ridge smile",
         "carry": "Ridge + yesterday's error", "boost": "Ridge + error + boosting"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 160})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def smile(panel: pd.DataFrame, path, symbol: str = "NIFTY", day: str | None = None):
    day = pd.Timestamp(day) if day else sorted(panel.date.unique())[len(panel.date.unique()) // 2]
    d = panel[panel.date == day]
    exp = (d.groupby("expiry").size()).idxmax()
    one = d[d.expiry == exp]
    grid = np.linspace(one.m.min(), one.m.max(), 200)
    fit = fit_smile(d).predict(smile_features(grid, np.full(200, one["T"].iloc[0])))
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.scatter(one.m, one.iv * 100, s=14, color="#222", alpha=0.65, label="Market")
    ax.plot(grid, fit * 100, color=COLOR["ridge"], lw=2.2, label="Ridge smile")
    ax.axhline(atm_vol(d) * 100, color=COLOR["flat"], lw=2.2, ls="--", label="Flat Black-Scholes")
    ax.set(xlabel="Moneyness  ln(K/F) / √T   (puts left, calls right)", ylabel="Implied volatility (%)",
           title=f"{symbol} smile, {pd.Timestamp(day):%d %b %Y}, {int(one.days.iloc[0])} days to expiry")
    ax.legend(frameon=False)
    _save(fig, path)


def model_bars(table: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    names = list(table.index)[::-1]
    v = table.vol_points_mae[names]
    ax.barh([LABEL[n] for n in names], v, color=[COLOR[n] for n in names], height=0.62)
    for i, x in enumerate(v):
        ax.text(x + 0.03, i, f"{x:.2f}", va="center")
    ax.set(xlabel="Mean absolute error (volatility points)", title="Test-period error, lower is better")
    _save(fig, path)


def over_time(vol: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    roll = vol[["ridge", "carry", "boost"]].rolling(20).mean()
    for m in roll:
        ax.plot(roll.index, roll[m], color=COLOR[m], lw=1.9, label=LABEL[m])
    ax.set(ylabel="MAE (volatility points)", title="20-day average error through the test period", ylim=(0, None))
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False)
    _save(fig, path)


def by_moneyness(pred: pd.DataFrame, path):
    bins = np.linspace(-0.6, 0.6, 13)
    mid = (bins[1:] + bins[:-1]) / 2
    g = pd.cut(pred.m, bins, labels=mid)
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for m in ["ridge", "carry", "boost"]:
        e = (100 * (pred[m] - pred.iv).abs()).groupby(g, observed=True).mean()
        ax.plot(e.index.astype(float), e.values, marker="o", ms=4, color=COLOR[m], lw=1.9, label=LABEL[m])
    ax.set(xlabel="Moneyness  ln(K/F) / √T", ylabel="MAE (volatility points)", title="Where the errors are", ylim=(0, None))
    ax.legend(frameon=False)
    _save(fig, path)


def bootstrap(res: dict, naive: tuple, path):
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.hist(res["samples"], bins=60, color="#BFD2EE")
    top = ax.get_ylim()[1]
    ax.axvline(0, color="#B03A2E", lw=1.8, label="No improvement")
    ax.axvline(res["reduction_pct"], color=COLOR["boost"], lw=2, label="Measured")
    ax.plot([res["ci_low"], res["ci_high"]], [top * 0.05] * 2, color=COLOR["boost"], lw=5, solid_capstyle="butt",
            label="95% interval, whole days")
    ax.plot(naive, [top * 0.14] * 2, color="#C98A2B", lw=5, solid_capstyle="butt", label="Naive interval, single options")
    ax.set(xlabel="Error reduction from boosting vs. ridge + yesterday's error (%)", yticks=[], title="Is the gain real?")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def convergence(path):
    F, K, T, s, r = 25000, 25500, 30 / 365, 0.14, 0.065
    exact = float(bs_price(F, K, T, s, r, True))
    n = np.arange(10, 401, 2)
    err = np.array([abs(binomial_price(F, K, T, s, r, True, int(i)) - exact) for i in n])
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.loglog(n, err, color=COLOR["boost"], lw=1.2, label="Binomial error")
    ax.loglog(n, err[0] * n[0] / n, color="#B03A2E", ls="--", label="1/N reference")
    ax.set(xlabel="Tree steps N", ylabel="Error (₹)", title="Binomial tree converges to Black-Scholes")
    ax.legend(frameon=False)
    _save(fig, path)
