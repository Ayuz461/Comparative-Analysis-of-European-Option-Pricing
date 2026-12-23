"""Is the improvement real? Moving-block bootstrap over trading days."""
from __future__ import annotations

import numpy as np
import pandas as pd


def block_bootstrap(daily: pd.DataFrame, better: str, worse: str, block: int = 10,
                    n_boot: int = 10_000, seed: int = 0) -> dict:
    """95% interval for the % error reduction of `better` over `worse`.

    Resamples whole days, because options on one day share the same market
    shock, and in blocks of consecutive days, because calm and volatile spells
    persist. Both models are resampled together (a paired comparison).
    """
    x = daily[[better, worse]].to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    reduction = 100 * (1 - means[:, 0] / means[:, 1])
    point = 100 * (1 - x[:, 0].mean() / x[:, 1].mean())
    lo, hi = np.percentile(reduction, [2.5, 97.5])
    return {"better": better, "worse": worse, "block": block, "reduction_pct": point,
            "ci_low": lo, "ci_high": hi, "days_won_pct": 100 * float((x[:, 0] < x[:, 1]).mean()),
            "days": n, "samples": reduction}


def row_bootstrap_naive(pred: pd.DataFrame, better: str, worse: str, n_boot: int = 1000, seed: int = 0) -> tuple:
    """The wrong way: treat every option as independent. Kept to show how misleading it is."""
    e = np.column_stack([(pred[m] - pred.iv).abs() for m in (better, worse)])
    rng = np.random.default_rng(seed)
    n = len(e)
    r = []
    for _ in range(n_boot):
        s = e[rng.integers(0, n, n)].mean(axis=0)
        r.append(100 * (1 - s[0] / s[1]))
    return tuple(np.percentile(r, [2.5, 97.5]))
