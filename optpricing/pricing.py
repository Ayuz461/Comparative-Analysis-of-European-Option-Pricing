"""Option pricing maths: Black-Scholes (forward form), binomial tree, implied volatility.

Everything is written in terms of the forward price F rather than the spot S.
With F = S * exp((r - q) * T) this is exactly the Black-Scholes formula, but it
removes the need to guess the dividend yield q (see data.implied_forward).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr  # standard normal CDF, vectorised


def bs_price(F, K, T, sigma, r, is_call):
    """Black-Scholes price of a European option from its forward price."""
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    s = np.maximum(sigma, 1e-12) * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    call = F * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - F * ndtr(-d1)
    return np.exp(-r * T) * np.where(is_call, call, put)


def bs_vega(F, K, T, sigma, r):
    """Change in price per 1.00 change in volatility."""
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    s = sigma * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    return np.exp(-r * T) * F * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(T)


def implied_vol(price, F, K, T, r, is_call, lo=0.01, hi=3.0, iters=60):
    """Invert Black-Scholes for volatility by bisection (vectorised).

    Bisection is slower than Newton but cannot diverge: price rises strictly
    with volatility, so a root inside [lo, hi] is always found. Prices outside
    the range the formula can produce return NaN.
    """
    price, F, K, T = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (price, F, K, T)))
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    ok = (price >= bs_price(F, K, T, a, r, is_call)) & (price <= bs_price(F, K, T, b, r, is_call))
    for _ in range(iters):
        mid = 0.5 * (a + b)
        too_low = bs_price(F, K, T, mid, r, is_call) < price
        a = np.where(too_low, mid, a)
        b = np.where(too_low, b, mid)
    return np.where(ok, 0.5 * (a + b), np.nan)


def binomial_price(F, K, T, sigma, r, is_call, steps=200):
    """European price on a Cox-Ross-Rubinstein tree (one option at a time).

    The tree is built on the forward, so the risk-neutral drift is zero and the
    up-probability is (1 - d) / (u - d).
    """
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (1.0 - d) / (u - d)
    ups = np.arange(steps + 1)
    terminal = F * u**ups * d ** (steps - ups)
    value = np.maximum(terminal - K, 0.0) if is_call else np.maximum(K - terminal, 0.0)
    for _ in range(steps):
        value = p * value[1:] + (1.0 - p) * value[:-1]
    return float(np.exp(-r * T) * value[0])
